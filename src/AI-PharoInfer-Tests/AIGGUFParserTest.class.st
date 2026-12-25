"
I write small GGUF files byte by byte and check what `AIGGUFParser` reads back, including
files that are cut short or corrupt, as an interrupted download leaves them.
"
Class {
	#name : 'AIGGUFParserTest',
	#superclass : 'TestCase',
	#instVars : [
		'bytes',
		'file'
	],
	#category : 'AI-PharoInfer-Tests-Tests',
	#package : 'AI-PharoInfer-Tests',
	#tag : 'Tests'
}

{ #category : 'accessing' }
AIGGUFParserTest >> expectedFailures [
	"Known bugs of AIGGUFParser. Remove a selector from here when its bug is fixed."

	^ #( testImpossibleArrayLengthIsRefusedBeforeAllocating testUnsupportedVersionIsAnError )
]

{ #category : 'writing' }
AIGGUFParserTest >> headerVersion: aVersion entries: aCount [
	bytes nextPutAll: 'GGUF' asByteArray.
	self integer: aVersion size: 4.
	self integer: 0 size: 8.
	self integer: aCount size: 8
]

{ #category : 'writing' }
AIGGUFParserTest >> integer: anInteger size: aSize [
	"Little-endian, two's complement."

	0 to: aSize - 1 do: [ :i | bytes nextPut: ((anInteger bitShift: -8 * i) bitAnd: 255) ]
]

{ #category : 'writing' }
AIGGUFParserTest >> key: aString type: anInteger [
	self string: aString.
	self integer: anInteger size: 4
]

{ #category : 'private' }
AIGGUFParserTest >> parse [
	^ self parse: bytes contents
]

{ #category : 'private' }
AIGGUFParserTest >> parse: aByteArray [
	file ensureDelete.
	file binaryWriteStreamDo: [ :stream | stream nextPutAll: aByteArray ].
	^ AIGGUFParser parseFile: file
]

{ #category : 'running' }
AIGGUFParserTest >> setUp [
	super setUp.
	bytes := WriteStream on: ByteArray new.
	file := FileLocator temp asFileReference / ('pharo-infer-' , UUID new asString36 , '.gguf')
]

{ #category : 'writing' }
AIGGUFParserTest >> string: aString [
	| encoded |
	encoded := aString utf8Encoded.
	self integer: encoded size size: 8.
	bytes nextPutAll: encoded
]

{ #category : 'running' }
AIGGUFParserTest >> tearDown [
	file ensureDelete.
	super tearDown
]

{ #category : 'tests' }
AIGGUFParserTest >> testFileCutAnywhereIsAnError [
	"An interrupted download must be refused, wherever it stopped."

	| whole |
	self writeSmallModel.
	whole := bytes contents.
	self assert: (self parse: whole) metadata size equals: 3.
	0 to: whole size - 1 do: [ :size |
		self
			should: [ self parse: (whole copyFrom: 1 to: size) ]
			raise: Error
			description: 'accepted a file cut after ' , size printString , ' bytes' ]
]

{ #category : 'tests' }
AIGGUFParserTest >> testFloatsAndBooleans [
	| metadata |
	self headerVersion: 3 entries: 4.
	self key: 'f32' type: 6.
	self integer: -1.5 asIEEE32BitWord size: 4.
	self key: 'f64' type: 12.
	self integer: 16r3FB999999999999A size: 8.
	self key: 'yes' type: 7.
	self integer: 1 size: 1.
	self key: 'no' type: 7.
	self integer: 0 size: 1.
	metadata := self parse metadata.
	self assert: (metadata at: 'f32') equals: -1.5.
	self assert: (metadata at: 'f64') equals: 0.1.
	self assert: (metadata at: 'yes').
	self deny: (metadata at: 'no')
]

{ #category : 'tests' }
AIGGUFParserTest >> testImpossibleArrayLengthIsRefusedBeforeAllocating [
	"The length is refused because the file is too short for it, not because memory ran out:
	 a corrupt length that does fit in memory would freeze the image."

	| message |
	self headerVersion: 3 entries: 1.
	self key: 'k' type: 9.
	self integer: 0 size: 4.
	self integer: 1 << 50 size: 8.
	message := [
	           self parse.
	           'accepted' ]
		           on: Error
		           do: [ :error | error messageText ].
	self assert: (message includesSubstring: 'array length')
]

{ #category : 'tests' }
AIGGUFParserTest >> testImpossibleStringLengthIsAnError [
	self headerVersion: 3 entries: 1.
	self integer: 1 << 62 size: 8.
	self should: [ self parse ] raise: Error
]

{ #category : 'tests' }
AIGGUFParserTest >> testIntegersOfEveryWidthKeepTheirSign [
	| metadata |
	self headerVersion: 3 entries: 8.
	#( #( 'u8' 0 1 255 ) #( 'i8' 1 1 -128 ) #( 'u16' 2 2 65535 ) #( 'i16' 3 2 -32768 ) #( 'u32' 4 4 4294967295 )
	   #( 'i32' 5 4 -2147483648 ) #( 'u64' 10 8 18446744073709551615 ) #( 'i64' 11 8 -9223372036854775808 ) ) do: [ :each |
		self key: each first type: each second.
		self integer: each fourth size: each third ].
	metadata := self parse metadata.
	self assert: (#( 'u8' 'i8' 'u16' 'i16' 'u32' 'i32' 'u64' 'i64' ) collect: [ :each | metadata at: each ]) equals:
		#( 255 -128 65535 -32768 4294967295 -2147483648 18446744073709551615 -9223372036854775808 )
]

{ #category : 'tests' }
AIGGUFParserTest >> testNestedArrays [
	self headerVersion: 3 entries: 1.
	self key: 'nested' type: 9.
	self integer: 9 size: 4.
	self integer: 2 size: 8.
	#( #( 1 2 ) #( 3 ) ) do: [ :inner |
		self integer: 0 size: 4.
		self integer: inner size size: 8.
		inner do: [ :each | self integer: each size: 1 ] ].
	self assert: (self parse metadata at: 'nested') equals: #( #( 1 2 ) #( 3 ) )
]

{ #category : 'tests' }
AIGGUFParserTest >> testOtherFileIsAnError [
	self should: [ self parse: 'PK34 this is a zip file, not a model' asByteArray ] raise: Error.
	file ensureDelete.
	self should: [ AIGGUFParser parseFile: file ] raise: Error
]

{ #category : 'tests' }
AIGGUFParserTest >> testTextOutsideAscii [
	| text |
	text := String withAll: { (Character value: 233). (Character value: 16r6F22). (Character value: 16r1F980) }.
	self headerVersion: 3 entries: 1.
	self key: 'general.author' type: 8.
	self string: text.
	self assert: (self parse metadata at: 'general.author') equals: text
]

{ #category : 'tests' }
AIGGUFParserTest >> testTokenThatIsNotValidUtf8IsKept [
	"Vocabularies contain tokens that are only a part of a character."

	self headerVersion: 3 entries: 2.
	self key: 'token' type: 8.
	self integer: 1 size: 8.
	bytes nextPut: 16rF0.
	self key: 'after' type: 0.
	self integer: 7 size: 1.
	self assert: (self parse metadata at: 'token') size equals: 1.
	self assert: (self parse metadata at: 'after') equals: 7
]

{ #category : 'tests' }
AIGGUFParserTest >> testTokenizerData [
	| data |
	self writeSmallModel.
	data := self parse tokenizerData.
	self assert: (data at: 'tokens') equals: #( 'a' 'b' ).
	self assert: (data at: 'eos_token_id') equals: 2.
	self deny: (data includesKey: 'bos_token_id')
]

{ #category : 'tests' }
AIGGUFParserTest >> testUnknownValueTypeIsAnError [
	self headerVersion: 3 entries: 1.
	self key: 'k' type: 13.
	self should: [ self parse ] raise: Error
]

{ #category : 'tests' }
AIGGUFParserTest >> testUnsupportedVersionIsAnError [
	"Version 1 uses 32-bit lengths, and a later version may change the layout again."

	self headerVersion: 99 entries: 0.
	self should: [ self parse ] raise: Error
]

{ #category : 'writing' }
AIGGUFParserTest >> writeSmallModel [
	self headerVersion: 3 entries: 3.
	self key: 'general.name' type: 8.
	self string: 'tiny'.
	self key: 'tokenizer.ggml.tokens' type: 9.
	self integer: 8 size: 4.
	self integer: 2 size: 8.
	self string: 'a'.
	self string: 'b'.
	self key: 'tokenizer.ggml.eos_token_id' type: 4.
	self integer: 2 size: 4
]
